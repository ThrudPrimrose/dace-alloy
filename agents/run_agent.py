# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The runner of the agent studies: one model, one configuration, one task of a study. A chat loop over an
OpenAI-compatible endpoint (vLLM) with file tools and the configuration's help tool; the folder it leaves is the
submission.

    python agents/run_agent.py TASK CONFIG OUT --endpoint run-<id>/endpoint.json [--study tensix|softhier]
                               [--tokens 50000000] [--output 12000000]

Studies: tensix (agents/tensix/agents: files only, no judge or compiler here; agents/job.py grades the folder on the
card) and softhier (agents/softhier: in the docs and tool configurations the `build_check` tool builds the folder's
kernel.c with the SDK in the SoftHier v1 image, SOFTHIER_IMAGE). Episodes are blind (frozen E3 protocol, 12-01): no
tool runs the kernel or tells its correctness or time; the folder is graded after every episode is in.
CONFIG: none | tool (ask) | docs | docs-facts (docs over FACTS_TREE: the vendor pages plus alloy/FACTS.md, the Alloy
catalog's rows of the target as text, agents/tools/facts.py; no ask) | tool-nocheck (tool without `ask-all`, the
sequence check: each request is checked alone) | tool-raw (tool whose answers keep the instruction lines and drop
the notes and the code: the raw-instruction granularity). ALLOY_REPO: the Alloy checkout (tool);
DOCS_TREE: the vendor tree of `docs` (tensix: the tt-metal tree; softhier: the docs-md-softhier pages).
endpoint.json names its key by file (``key_file``, a vLLM job of ours) or by environment variable (``key_env``, a
hosted service): ``NAME*`` takes every set NAME and NAME_<n>, dropping one whose key an earlier one holds, and the
episode starts on key KEY_SLOT modulo their count; a key the service throttles (429) hands the request to the next
key at once. A request every key refused, or a failed one (5xx, a lost connection), waits and is sent again, as often
as it takes: it never ends the episode. Requests share one kept-alive connection (one proxy tunnel per episode).
Hosted keys are paced: every episode takes a send slot under one lock (KEY_PACER, default ~/.cache/alloy/key-pacer),
at most 14 per key per minute, since the service counts refused requests against its limit of 15.
"""

import argparse
import fcntl
import hashlib
import http.client
import io
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE / "tools"))
import helptool

#: Each study's folder: its SPEC.md, tasks.json and briefs/.
STUDIES = {"tensix": HERE / "tensix" / "agents", "softhier": HERE / "softhier", "gh200": HERE / "gh200",
           "mi300a": HERE / "mi300a", "avx512": HERE / "avx512"}  # fmt: skip
#: The accelerator studies (agents/accel/host.py): the submission file and the image whose compiler builds it.
ACCEL = {"gh200": ("kernel.cu", "NVIDIA_IMAGE"), "mi300a": ("kernel.hip", "ROCM_IMAGE"),
         "avx512": ("kernel.c", "NVIDIA_IMAGE")}  # fmt: skip
STUDY = STUDIES["tensix"]


def shared() -> dict[str, pathlib.Path]:
    """Files the agent may read besides its own folder (read-only)."""
    files = {
        name: STUDY / name.removeprefix("agents/")
        for name in ("SPEC.md", "tasks.json", "e3/tasks.json", "agents/SPEC.md", "agents/tasks.json")
        if (STUDY / name.removeprefix("agents/")).is_file()
    }
    if spec_override := os.environ.get("SPEC_FILE"):
        spec_path = pathlib.Path(spec_override)
        if spec_path.is_file():
            files["SPEC.md"] = spec_path
    graupel = HERE / "accel" / "ref" / "graupel_cell.h"
    if graupel.is_file():
        files["graupel_ref.h"] = graupel
    return files


def tool(name: str, description: str, **params: str) -> dict:
    props = {key: {"type": "string", "description": text} for key, text in params.items()}
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(params)}}}  # fmt: skip


FILE_TOOLS = [
    tool("list_files", "The files in your folder."),
    tool("read_file", "A file of your folder, or SPEC.md / tasks.json / graupel_ref.h.", path="file name"),
    tool("write_file", "Create or replace a file in your folder.", path="file name, no folders", content="full text"),
    tool("finish", "End the run: your folder is the submission.", summary="one line"),
]
HELP_TOOLS = {
    "tool": [tool("ask", "The Alloy ISA lookup: the arguments of `ask` (see the Help section).", args="arguments")],
    "docs": [
        tool(
            "docs",
            "The tt-metal v0.63.0 documentation pages (docs-md-tensix): the arguments of `docs` (see the Help section).",
            args="arguments",
        )
    ],
}
#: SoftHier's `docs` reads the docs-md-softhier pages, not a tt-metal tree.
SOFTHIER_DOCS = tool("docs", "The SoftHier vendor documentation (softhier-sdk README and runtime headers, RVV 1.0): the "
                     "arguments of `docs` (see the Help section).", args="arguments")  # fmt: skip
#: SoftHier's compile-only check of the docs and tool configurations (the bench's build_check, frozen E3 protocol 12-01):
#: never a run, a correctness or a time, so the episode stays blind.
BUILD_CHECK = tool("build_check", "Build kernel.c of your folder with the SoftHier SDK: the compiler's errors, or "
                   '"build ok". It does not run the kernel.')  # fmt: skip
#: The feedback configurations (docs-score, tool-score; SoftHier only): their base configuration's tools and brief plus
#: `score`, which runs the kernel on GVSoC on sample inputs, so the episode is no longer blind.
SCORE = tool("score", "Build kernel.c of your folder and run it on SoftHier (GVSoC) on fixed sample inputs: correct, "
             "the simulated time in ns, and the speed over the expert kernel, or the first error. The final grade "
             "uses other inputs.")  # fmt: skip
SCORE_HELP = """

`score` builds and runs your folder's kernel.c on GVSoC with sample inputs and answers one JSON line: `correct`, the
error ratio, the simulated time `ns`, `speedup_vs_expert` (1.0 matches the expert kernel), or the first error. The final
grade runs other inputs. Use it as often as you like.

    score                        # build, run, and time kernel.c
"""
#: brief.md's blind sentence (wrapped over lines there), replaced by SCORED in the feedback configurations
BLIND = re.compile(r"No\s+tool runs your kernel or tells you its correctness or time\s+during the run\.")
SCORED = "The `score` tool runs your kernel on sample inputs during the run; the grade uses other inputs."


def base(config: str) -> str:
    """The configuration a feedback configuration extends: docs-score -> docs."""
    return config.removesuffix("-score")


def family(config: str) -> str:
    """The tools and help a configuration starts from: docs-facts (and docs-facts-score) -> docs, tool-nocheck and
    tool-raw -> tool."""
    return base(config).removesuffix("-facts").removesuffix("-nocheck").removesuffix("-raw")


#: tool-nocheck: `ask-all` refused, so a gain of tool over tool-nocheck is the sequence check's.
SEQUENCE_CHECK = True
NOCHECK_HELP = """
This configuration has no `ask ask-all`: each `ask` request is checked alone, and no tool checks a sequence of them.
"""
#: tool-raw: an answer keeps its verdict and instruction lines (and setup), not its notes or code, so a gain of tool
#: over tool-raw is the operand preparation, protocol notes and template code of a row.
RAW = False
RAW_HELP = """
In this configuration an `ask` answer names the instructions and SDK calls of a feasible request and how to build,
but carries no notes and no code: write the operand preparation and the waits yourself.
"""


def raw(answer: str) -> str:
    """An ask answer at the raw-instruction granularity: the verdict line and its indented lines except notes."""
    kept: list[str] = []
    for line in answer.splitlines():
        if kept and not line.startswith("  "):  # the code template after the indented block
            break
        if not line.startswith("  note:"):
            kept.append(line)
    return "\n".join(kept)


#: docs-facts: the help's line on the Alloy catalog page in the docs tree.
FACTS_HELP = """
The pages also hold `alloy/FACTS.md`: the Alloy catalog's entries for this target (the machine model, the scratchpad
limit, and every operation's tested code with how it was checked and its notes). Read it with `docs grep` and `docs read`.
Where the page names an `ask` request, the page itself holds the answer: this configuration has no `ask` tool.
"""


#: Blackhole's offline compile-only check (validates config.json + cross-compiles reader/writer/compute against
#: tt-metal v0.63.0 and tt-llk headers for BRISC/NCRISC/TRISC0-2; never runs on hardware).
TENSIX_BUILD_CHECK = tool(
    "build_check",
    "Validate config.json and statically cross-compile reader.cpp, writer.cpp, and compute.cpp against tt-metal "
    'v0.63.0 / tt-llk for Blackhole: the compiler errors, or "build ok". It does not run on hardware.',
)
#: The accelerator studies' docs: the bench's docs-md pages of the target.
ACCEL_DOCS = {"gh200": "CUDA 13.4 / PTX ISA (Hopper sm_90a)", "mi300a": "HIP 7.2 and the CDNA 3 ISA (gfx942)",
              "avx512": "Intel intrinsics and x86 vector ISA (AVX-512)"}  # fmt: skip
#: The judge's longest build, with the image's start.
CHECK_TIMEOUT = 600
#: softhier/host.py score: its build (BUILD_TIMEOUT 300 s) and simulation (RUN_TIMEOUT 600 s), with the image's start.
SCORE_TIMEOUT = 960


def in_image(image: str, binds: list[pathlib.Path], argv: list[str]) -> list[str]:
    """The command line running argv in image: a singularity .sif (ault), or a Container Engine EDF .toml (Alps:
    beverin, one job step beside the agents) whose own mounts hold the binds."""
    if image.endswith(".toml"):
        return ["srun", "--overlap", "--ntasks=1", "--cpus-per-task=1", f"--environment={image}", *argv]
    return ["singularity", "exec", *[arg for path in binds for arg in ("-B", f"{path}:{path}")], image, *argv]


#: Waits before a Slurm step that failed to start is tried again; after the last the episode stops.
STEP_WAITS = (30, 120, 600)


class HeaderError(RuntimeError):
    """vLLM could not parse gpt-oss's own tool-call header (HTTP 500) on every one of a request's ``header_tries``."""


class StepError(RuntimeError):
    """A build_check step Slurm or the Container Engine refused: the machine's fault, never shown to the model."""


def run_check(argv: list[str], timeout: int = CHECK_TIMEOUT, stage: str = "the build") -> str:
    """The build's output for the model. A Container Engine step (srun) that Slurm refused (srun's own error lines
    and none of the build's) is tried again, then stops the episode without run.json, so it is rerun, never scored as
    the model's failure."""
    for wait in (*STEP_WAITS, None):
        try:
            done = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"error: {stage} ran past {timeout} s"
        text = (done.stdout + done.stderr).strip()
        refused = (
            argv[0] == "srun" and done.returncode != 0 and not done.stdout.strip() and "srun: error" in done.stderr
        )
        if not refused:
            return text
        if wait is None:
            raise StepError(text[-2000:])
        print(f"build_check step refused, again in {wait} s: {text[-300:]}", file=sys.stderr, flush=True)
        time.sleep(wait)
    raise AssertionError("unreachable")


def check_softhier(task: str, out: pathlib.Path) -> str:
    """host.py check on the folder, inside the SoftHier image: "build ok" or the compiler's errors."""
    image = os.environ.get("SOFTHIER_IMAGE", "")
    if not image:
        return "error: SOFTHIER_IMAGE is not set in this environment (files-only run)"
    argv = in_image(image, [out, STUDY], ["python3", str(STUDY / "host.py"), "check", task, str(out)])
    return run_check(argv)


def score_softhier(task: str, out: pathlib.Path) -> str:
    """host.py score on the folder, inside the SoftHier image: one JSON line (correct, ns, speed over the expert)."""
    image = os.environ.get("SOFTHIER_IMAGE", "")
    if not image:
        return "error: SOFTHIER_IMAGE is not set in this environment (files-only run)"
    argv = in_image(image, [out, STUDY], ["python3", str(STUDY / "host.py"), "score", task, str(out)])
    return run_check(argv, SCORE_TIMEOUT, "the build and simulation")


def check_tensix(task: str, out: pathlib.Path) -> str:
    """Offline Blackhole build_check via TENSIX_IMAGE (singularity) or local TT_METAL_HOME + TT_RISCV_CXX."""
    image = os.environ.get("TENSIX_IMAGE", "")
    script = str(STUDY / "build_check.py")
    if image:
        argv = in_image(image, [out, STUDY], ["python3", script, "check", task, str(out)])
    elif os.environ.get("TT_METAL_HOME") or os.environ.get("TT_RISCV_CXX"):
        argv = [sys.executable, script, "check", task, str(out)]
    else:
        return "error: neither TENSIX_IMAGE nor TT_METAL_HOME is set in this environment (files-only run)"
    return run_check(argv)


def check_accel(task: str, out: pathlib.Path) -> str:
    """agents/accel/host.py check in the study's image (or locally when set to 'local'): "build ok" or compiler errors."""
    image = os.environ.get(ACCEL[STUDY.name][1], "")
    if not image:
        return f"error: {ACCEL[STUDY.name][1]} is not set in this environment (files-only run)"
    if image == "local":
        argv = [sys.executable, str(HERE / "accel" / "host.py"), "check", STUDY.name, task, str(out)]
    else:
        argv = in_image(
            image, [out, HERE], ["python3", str(HERE / "accel" / "host.py"), "check", STUDY.name, task, str(out)]
        )
    return run_check(argv)


def accel_tools(study: str, config: str, tools: list[dict]) -> list[dict]:
    """An accelerator study's tools: `docs` naming the target, and build_check in docs and tool when its image is set."""
    docs = tool("docs", f"The {ACCEL_DOCS[study]} documentation pages: the arguments of `docs` (see the Help "
                "section).", args="arguments")  # fmt: skip
    tools = [docs if t is HELP_TOOLS["docs"][0] else t for t in tools]
    if config in ("docs", "tool") and os.environ.get(ACCEL[study][1]):
        name = ACCEL[study][0]
        tools = tools + [tool("build_check", f"Compile and link {name} of your folder into the fixed host with the "
                              'build line of SPEC.md: the compiler\'s errors, or "build ok". It does not run the '
                              "kernel.")]  # fmt: skip
    return tools


def tools_for(study: str, config: str) -> list[dict]:
    """Tool declarations exposed to the agent for ``study`` and ``config``: a -score configuration adds ``score``."""
    scored = config != base(config)
    if scored and study != "softhier":
        raise SystemExit("the -score configurations run on softhier only (GVSoC in the image)")
    if family(config) != base(config) and study != "softhier":
        raise SystemExit(f"{config} runs on softhier only (e3_episodes.sh builds its FACTS_TREE there)")
    tools = blind_tools(study, family(config))
    return tools + [SCORE] if scored and os.environ.get("SOFTHIER_IMAGE") else tools


def blind_tools(study: str, config: str) -> list[dict]:
    tools = FILE_TOOLS + HELP_TOOLS.get(config, [])
    if study == "softhier":
        tools = [SOFTHIER_DOCS if t is HELP_TOOLS["docs"][0] else t for t in tools]
        if config in ("docs", "tool") and os.environ.get("SOFTHIER_IMAGE"):
            tools = tools + [BUILD_CHECK]
    elif study in ACCEL:
        tools = accel_tools(study, config, tools)
    elif study == "tensix":
        if config in ("docs", "tool") and (
            os.environ.get("TENSIX_IMAGE") or os.environ.get("TT_METAL_HOME") or os.environ.get("TT_RISCV_CXX")
        ):
            tools = tools + [TENSIX_BUILD_CHECK]
    return tools


def file_tool(name: str, args: dict, out: pathlib.Path) -> str:
    """read_file (a shared file or one of the folder's) or write_file (into the folder): a plain file name only."""
    path = args.get("path", "")
    if name == "read_file" and path in shared():
        return helptool.capped(shared()[path].read_text())
    if "/" in path or path.startswith(".") or not path:
        return f"error: {path!r}: a plain file name in your folder"
    if name == "read_file":
        target = out / path
        return helptool.capped(target.read_text(errors="replace")) if target.is_file() else f"error: no file {path}"
    content = args.get("content")
    if not isinstance(content, str):  # a patch or line range in place of the file (oss120b, 12-02) wiped it
        return "error: write_file takes content, the whole new file as a string; the file is unchanged"
    (out / path).write_text(content)
    return f"wrote {path}"


def call(name: str, args: dict, out: pathlib.Path, task: str = "") -> tuple[str, bool]:
    """A tool call's answer and whether the run ends."""
    if name == "finish":
        return "done", True
    if name == "build_check":
        checker = check_accel if STUDY.name in ACCEL else check_tensix if STUDY == STUDIES["tensix"] else check_softhier
        answer = helptool.capped(checker(task, out))
        helptool.log("checks.log", [task], answer)
        return answer, False
    if name == "score":
        answer = helptool.capped(score_softhier(task, out))
        helptool.log("scores.log", [task], answer)
        return answer, False
    if name == "list_files":
        return "\n".join(sorted(p.name for p in out.iterdir() if p.is_file())), False
    if name in ("read_file", "write_file"):
        return file_tool(name, args, out), False
    if name in ("ask", "docs"):
        return help_call(name, args), False
    return f"error: no tool {name}", False


def help_call(name: str, args: dict) -> str:
    """The answer of an `ask` or `docs` call, logged; tool-nocheck refuses `ask-all`."""
    request = helptool.request(name, args)
    if name == "ask" and not SEQUENCE_CHECK and "ask-all" in request:
        return "error: this configuration has no ask-all; check each request with `ask ask`"
    answer = helptool.capped((helptool.ask(request) if name == "ask" else helptool.docs(request))[0])
    if name == "ask" and RAW:
        answer = raw(answer)
    helptool.log("asks.log" if name == "ask" else "docs.log", request, answer)
    return answer


#: Seconds before resending a refused request: doubling from the first to the last. The ETH proxy refuses in bursts
#: of minutes (tunnel 503, 12-01): a 600 s cap left oss120b episodes idle long after it recovered.
RETRY_WAITS = (30.0, 240.0)
#: Seconds before resending a request every key throttled (429): the service allows 15 requests per minute per key.
THROTTLE_WAITS = (5.0, 15.0)
#: HTTP statuses a request is resent after: throttled, overloaded (Anthropic 529), or the service failing.
RETRY_STATUSES = {408, 429, 500, 502, 503, 504, 529}
ANTHROPIC_VERSION = "2023-06-01"


def is_anthropic(url: str) -> bool:
    """Whether ``url`` targets Anthropic's Messages API rather than an OpenAI-compatible endpoint."""
    return "api.anthropic.com" in url


def is_openai(url: str) -> bool:
    """Whether ``url`` targets OpenAI's own API, which takes tools with reasoning only through /responses."""
    return "api.openai.com" in url


def responses_input(messages: list[dict]) -> list[dict]:
    """OpenAI-style chat messages as Responses API input items (tool calls and results become function items)."""
    items: list[dict] = []
    for msg in messages:
        if msg["role"] == "tool":
            items.append(
                {"type": "function_call_output", "call_id": msg["tool_call_id"], "output": str(msg["content"])}
            )
            continue
        if msg.get("content"):
            items.append({"role": msg["role"], "content": str(msg["content"])})
        items.extend(
            {
                "type": "function_call",
                "call_id": tc["id"],
                "name": tc["function"]["name"],
                "arguments": tc["function"].get("arguments") or "{}",
            }
            for tc in msg.get("tool_calls") or []
        )
    return items


def openai_payload(body: dict) -> dict:
    """A chat-completions body as an OpenAI Responses API body: /chat/completions refuses function tools together with
    reasoning_effort (HTTP 400 for gpt-6-luna and gpt-6.1-terra, 12-07)."""
    payload: dict = {"model": body["model"], "input": responses_input(body["messages"]), "store": False}
    if "max_tokens" in body:
        payload["max_output_tokens"] = body["max_tokens"]
    if body.get("effort"):
        payload["reasoning"] = {"effort": body["effort"]}
    if body.get("tools"):
        payload["tools"] = [
            {
                "type": "function",
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "parameters": t["function"]["parameters"],
            }
            for t in body["tools"]
        ]
    return payload


def responses_reply(resp: dict) -> dict:
    """An OpenAI Responses API reply in the chat-completions reply shape."""
    texts: list[str] = []
    tool_calls: list[dict] = []
    for item in resp.get("output") or []:
        if item.get("type") == "message":
            texts += [c.get("text", "") for c in item.get("content") or [] if c.get("type") == "output_text"]
        elif item.get("type") == "function_call":
            tool_calls.append(
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item.get("arguments") or "{}"},
                }
            )
    message: dict = {"role": "assistant", "content": "\n".join(texts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    u = resp.get("usage") or {}
    prompt, out = int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0)
    cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": out,
        "total_tokens": prompt + out,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    # an incomplete response (max_output_tokens) lost its end, like chat-completions' "length"
    finish = "length" if resp.get("status") == "incomplete" else "stop"
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}


def add_user_block(converted: list[dict], block: dict) -> None:
    """Append ``block`` to the trailing user message, or open one (Anthropic wants tool results and text in one turn)."""
    if converted and converted[-1]["role"] == "user":
        converted[-1]["content"].append(block)
    else:
        converted.append({"role": "user", "content": [block]})


def tool_use_block(tc: dict) -> dict:
    """One OpenAI tool call as an Anthropic ``tool_use`` block."""
    raw_args = tc["function"].get("arguments") or "{}"
    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    if not isinstance(parsed, dict):
        parsed = {}
    return {"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": parsed}


def assistant_blocks(msg: dict) -> list[dict]:
    """The text and tool_use blocks of one assistant message."""
    blocks: list[dict] = []
    if msg.get("content"):
        blocks.append({"type": "text", "text": str(msg["content"])})
    blocks.extend(tool_use_block(tc) for tc in msg.get("tool_calls") or [])
    return blocks


def cache_last_user(converted: list[dict]) -> None:
    """Mark the last non-empty user message as a cache breakpoint once the history has three messages."""
    if len(converted) < 3:
        return
    for entry in reversed(converted):
        if entry["role"] == "user" and entry["content"]:
            entry["content"][-1]["cache_control"] = {"type": "ephemeral"}
            return


def anthropic_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Convert OpenAI-style chat messages to Anthropic ``(system_blocks, messages)`` with prompt caching."""
    system_parts: list[str] = []
    converted: list[dict] = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            if msg.get("content"):
                system_parts.append(str(msg["content"]))
        elif role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": str(msg.get("content") or ""),
            }
            add_user_block(converted, result)
        elif role == "assistant":
            blocks = assistant_blocks(msg)
            if blocks:
                converted.append({"role": "assistant", "content": blocks})
        else:
            add_user_block(converted, {"type": "text", "text": str(msg.get("content") or "")})
    system_blocks = (
        [{"type": "text", "text": "\n\n".join(system_parts), "cache_control": {"type": "ephemeral"}}]
        if system_parts
        else []
    )
    cache_last_user(converted)
    return system_blocks, converted


def flatten_tool_blocks(messages: list[dict]) -> list[dict]:
    """Rewrite tool_use/tool_result blocks as text when a final turn omits ``tools`` (Anthropic requires tools otherwise)."""
    out: list[dict] = []
    for entry in messages:
        blocks: list[dict] = []
        for b in entry["content"]:
            kind = b.get("type")
            if kind == "tool_use":
                blocks.append({"type": "text", "text": f"[tool call {b['name']}: {json.dumps(b.get('input') or {})}]"})
            elif kind == "tool_result":
                blocks.append({"type": "text", "text": f"[tool result]: {b.get('content', '')}"})
            else:
                blocks.append(b)
        out.append({"role": entry["role"], "content": blocks})
    return out


def anthropic_payload(body: dict) -> dict:
    """Convert an OpenAI chat-completions request body into an Anthropic Messages API request body."""
    system_blocks, msgs = anthropic_messages(body["messages"])
    if not body.get("tools"):
        msgs = flatten_tool_blocks(msgs)
    payload: dict = {
        "model": body["model"],
        "max_tokens": min(int(body.get("max_tokens") or 8192), 16384),
        "messages": msgs,
    }
    if body.get("effort"):
        payload["output_config"] = {"effort": body["effort"]}
    if system_blocks:
        payload["system"] = system_blocks
    if body.get("tools"):
        tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"]["parameters"],
            }
            for t in body["tools"]
        ]
        tools[-1]["cache_control"] = {"type": "ephemeral"}
        payload["tools"] = tools
    return payload


def anthropic_reply(resp: dict) -> dict:
    """Convert an Anthropic Messages API response into the OpenAI chat-completions reply shape."""
    texts: list[str] = []
    tool_calls: list[dict] = []
    for block in resp.get("content") or []:
        if block.get("type") == "text":
            texts.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            tool_calls.append(
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {"name": block["name"], "arguments": json.dumps(block.get("input") or {})},
                }
            )
    message: dict = {"role": "assistant", "content": "\n".join(texts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    u = resp.get("usage") or {}
    uncached = int(u.get("input_tokens") or 0)
    cache_create = int(u.get("cache_creation_input_tokens") or 0)
    cache_read = int(u.get("cache_read_input_tokens") or 0)
    out = int(u.get("output_tokens") or 0)
    prompt = uncached + cache_create + cache_read
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": out,
        "total_tokens": prompt + out,
        "prompt_tokens_details": {"cached_tokens": cache_read},
        "cache_creation_input_tokens": cache_create,
        "uncached_input_tokens": uncached,
    }
    finish = "length" if resp.get("stop_reason") == "max_tokens" else resp.get("stop_reason")
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}


def keys(names: str, environ: dict[str, str]) -> list[str]:
    """The distinct keys ``names`` (comma-separated; ``NAME*`` = NAME and every NAME_<n>) select, in order."""
    found: list[str] = []
    for entry in (name.strip() for name in names.split(",") if name.strip()):
        prefix = entry.removesuffix("*")
        pattern = re.compile(
            rf"{re.escape(prefix)}(?:_(\d+))?" if entry.endswith("*") else rf"{re.escape(entry)}((?!))?"
        )  # exact name: the group never matches
        suffix = {name: match[1] for name in environ if (match := pattern.fullmatch(name)) and environ[name].strip()}
        for name in sorted(suffix, key=lambda name: -1 if suffix[name] is None else int(suffix[name])):
            if environ[name].strip() not in found:
                found.append(environ[name].strip())
    if not found:
        raise SystemExit(f"no key set for {names}")
    return found


#: Each endpoint's kept-alive connection: an episode opens one proxy tunnel, not one per request (12-02: 40 episodes
#: opened a tunnel per request, and the ETH proxy refused tunnels in bursts, 503).
CONNECTIONS: dict[str, http.client.HTTPConnection] = {}


def address(url: str) -> tuple[str, int]:
    """``url``'s host and port, the scheme's default port when it names none."""
    parts = urllib.parse.urlsplit(url)
    return parts.hostname or "", parts.port or (443 if parts.scheme == "https" else 80)


def connection(url: str) -> http.client.HTTPConnection:
    """``url``'s connection, through the scheme's proxy (https_proxy, no_proxy) when one is set."""
    if url not in CONNECTIONS:
        scheme, (host, port) = urllib.parse.urlsplit(url).scheme, address(url)
        proxy = None if urllib.request.proxy_bypass(host) else urllib.request.getproxies().get(scheme)
        kind = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        CONNECTIONS[url] = kind(*(address(proxy) if proxy else (host, port)), timeout=1800)  # getproxies: URLs
        if proxy:
            CONNECTIONS[url].set_tunnel(host, port)
    return CONNECTIONS[url]


def post(url: str, path: str, body: bytes, headers: dict[str, str]) -> tuple[int, bytes]:
    """One POST on ``url``'s kept-alive connection; a connection the far end closed while idle is opened again once."""
    for attempt in (0, 1):
        conn = connection(url)
        reused = conn.sock is not None
        try:
            conn.request("POST", path, body, headers)
            reply = conn.getresponse()
            return reply.status, reply.read()
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
            CONNECTIONS.pop(url).close()
            if not reused or attempt:
                raise
        except BaseException:
            CONNECTIONS.pop(url).close()
            raise
    raise AssertionError("unreachable")


#: Sends per key per minute the pacer allows: the service's limit is 15 and counts refused requests too, so
#: episodes retrying a full key keep it full (12-02 01:19-01:34: no model got a turn through).
PER_MINUTE = 14
#: Concurrent in-flight requests per key the pacer allows (service limit is 10; 9 leaves 1 slot headroom).
MAX_PARALLEL = 9
#: Consecutive text-only replies tolerated before ending an episode with "no tool call".
MAX_NO_TOOL_NUDGES = 2
NO_TOOL_NUDGE = (
    "No tool call was made. Use write_file to save your submission file(s) in this folder, then call finish when done."
)


def max_parallel_limit() -> int:
    """In-flight request cap per key (KEY_MAX_PARALLEL env override, default MAX_PARALLEL)."""
    raw = os.environ.get("KEY_MAX_PARALLEL", "").strip()
    return max(1, int(raw)) if raw else MAX_PARALLEL


def acquire_slot(folder: pathlib.Path, key_hash: str, limit: int) -> io.TextIOBase | None:
    """Try to acquire one non-blocking OS flock slot for ``key_hash``; auto-released by kernel on process death."""
    for idx in range(limit):
        handle = (folder / f"slot-{key_hash}-{idx}.lock").open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            handle.close()
    return None


def release_slot(handle: io.TextIOBase | None) -> None:
    """Release an in-flight concurrency slot lock if held."""
    if handle is None:
        return
    try:
        fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        handle.close()


def take_send(pool: list[str], folder: pathlib.Path) -> tuple[str | None, float, io.TextIOBase | None]:
    """Under the lock: the first key of ``pool`` with < PER_MINUTE sends in the last minute, no Retry-After hold,
    and a free in-flight concurrency slot; else None and the wait seconds. Keys are stored as hashes."""
    folder.mkdir(parents=True, exist_ok=True)
    limit = max_parallel_limit()
    with (folder / "sends.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = folder / "sends.json"
        state = json.loads(state_path.read_text()) if state_path.is_file() and state_path.stat().st_size else {}
        now = time.time()
        waits: list[float] = []
        for key in pool:
            name = hashlib.sha256(key.encode()).hexdigest()[:16]
            sends = [t for t in state.get(name, []) if t > now - 60]
            held = state.get(name + ":held", 0.0)
            if len(sends) < PER_MINUTE and held <= now:
                slot = acquire_slot(folder, name, limit)
                if slot is not None:
                    state[name] = [*sends, now]
                    state_path.write_text(json.dumps(state))
                    return key, 0.0, slot
                waits.append(2.0)
                continue
            waits.append(max(held, sends[0] + 60 if len(sends) >= PER_MINUTE else 0.0) - now)
    return None, min(waits) if waits else 2.0, None


def pace(pool: list[str], folder: pathlib.Path) -> tuple[str, io.TextIOBase]:
    """The key and concurrency-slot lock for the next send, once one has room (take_send); the lock on ``folder`` is
    shared by every episode on these keys (KEY_PACER), keeping them under both per-minute and parallel caps."""
    while True:
        key, wait, slot = take_send(pool, folder)
        if key is not None and slot is not None:
            return key, slot
        time.sleep(max(0.5, wait) + random.uniform(0.0, 1.0))


def hold(key: str, folder: pathlib.Path, reply: str) -> None:
    """A key the service refused (429) gets no sends until its Retry-After (default 15 s; 4 s for parallel cap)."""
    match = re.search(r"[Rr]etry after (\d+)", reply)
    seconds = int(match[1]) if match else (4 if "max_parallel_requests" in reply else 15)
    with (folder / "sends.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state_path = folder / "sends.json"
        state = json.loads(state_path.read_text()) if state_path.is_file() and state_path.stat().st_size else {}
        state[hashlib.sha256(key.encode()).hexdigest()[:16] + ":held"] = time.time() + seconds
        state_path.write_text(json.dumps(state))


def attempt(url: str, path: str, data: bytes, key: str) -> tuple[dict | None, int, str]:
    """One send: the reply, else the status (0: no answer) and the cause to log. A refusal no wait cures raises."""
    headers = (
        {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
        if is_anthropic(url)
        else {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    )
    try:
        status, reply = post(url, path, data, headers)
        if status == 200:
            parsed = json.loads(reply)
            if is_anthropic(url):
                return anthropic_reply(parsed), 200, ""
            return (responses_reply(parsed) if is_openai(url) else parsed), 200, ""
        if status not in RETRY_STATUSES:
            detail = reply[:400].decode(errors="replace")
            print(f"http {status} from {url}: {detail}", file=sys.stderr, flush=True)
            raise urllib.error.HTTPError(url, status, detail, None, io.BytesIO(reply))  # type: ignore[arg-type]
        # The service's reason (which limit: per-minute, parallel requests, a key's budget) goes to the log.
        return None, status, f"HTTP {status} {reply[:160].decode(errors='replace')}".replace("\n", " ").strip()
    except urllib.error.HTTPError:
        raise
    except (OSError, http.client.HTTPException, ValueError) as error:  # refused, reset, a proxy's answer, a cut body
        return None, 0, f"{type(error).__name__} {error}"[:200]


def request_path(url: str) -> str:
    """The endpoint path of the service ``url`` names."""
    if is_anthropic(url):
        return "/messages"
    return "/responses" if is_openai(url) else "/chat/completions"


def wire_body(url: str, body: dict) -> dict:
    """The request body in the dialect of the service ``url`` names."""
    if is_anthropic(url):
        return anthropic_payload(body)
    return openai_payload(body) if is_openai(url) else body


def pacer_folder(anthropic: bool) -> pathlib.Path | None:
    """The shared key-pacer folder from KEY_PACER; Anthropic requests are never paced."""
    if anthropic or not os.environ.get("KEY_PACER"):
        return None
    return pathlib.Path(os.environ["KEY_PACER"])


def chat(url: str, pool: list[str], body: dict, log: list[float], header_tries: int = 0) -> dict:
    """One chat completion; a refused or lost request waits and is sent again, each wait appended to ``log``. A key the
    service throttles (429) hands the request to the next key at once; ``pool`` keeps that order, so the episode stays
    on the key that answered. When every key refused it waits THROTTLE_WAITS, never longer: an exponential wait starved
    the models with long turns while oss120b's short turns took every freed slot (glm53 2 turns in 10 min, 12-02). A
    failure (5xx, a lost connection) waits RETRY_WAITS, doubling over this request's failures only: counted over the
    episode, one bad hour made every later wait 600 s (oss120b on ault, 12-01). With ``header_tries``, a 500 on a
    tool-call header is sent again at once (it resamples) and raises HeaderError after that many."""
    anthropic = is_anthropic(url)
    path = urllib.parse.urlsplit(url).path + request_path(url)
    data = json.dumps(wire_body(url, body)).encode()
    folder = pacer_folder(anthropic)
    failures, refused, headers = 0, 0, 0
    while True:
        key, reply, status, cause = send(url, path, data, pool, folder)
        if reply is not None:
            return reply
        if header_tries and status == 500 and "header" in cause:
            headers += 1
            header_retry(cause, headers, header_tries)
            continue
        if status == 429 and folder:  # another client used the key: hold it; the pacer finds the next free one
            hold(key, folder, cause)
            print(f"retry: {cause}, paced", file=sys.stderr, flush=True)
            continue
        if status == 429:
            refused += 1
            pool.append(pool.pop(0))
            if refused < len(pool):
                print(f"retry: {cause}, next key", file=sys.stderr, flush=True)
                continue
        wait, failures = backoff(refused, failures)
        refused = 0
        log.append(wait)
        print(f"retry: {cause}, waiting {wait:.0f} s", file=sys.stderr, flush=True)  # e3.sh reads it as a throttled job
        time.sleep(wait)


def send(
    url: str, path: str, data: bytes, pool: list[str], folder: pathlib.Path | None
) -> tuple[str, dict | None, int, str]:
    """One paced send on the pool's first free key: the key, then ``attempt``'s reply, status, and cause."""
    slot: io.TextIOBase | None = None
    if folder:
        key, slot = pace(pool, folder)
    else:
        key = pool[0]
    try:
        return key, *attempt(url, path, data, key)
    finally:
        release_slot(slot)


def header_retry(cause: str, headers: int, header_tries: int) -> None:
    """A tool-call header 500 is sent again at once (it resamples), until ``header_tries`` of them raise HeaderError."""
    if headers >= header_tries:
        raise HeaderError(cause)
    print(f"retry: {cause}, at once", file=sys.stderr, flush=True)


def backoff(refused: int, failures: int) -> tuple[float, int]:
    """The wait and the request's failure count after it: every key throttled waits THROTTLE_WAITS, never growing (a
    per-minute slot frees within seconds); a failure waits RETRY_WAITS doubling, up to 1.5x so episodes refused
    together do not come back in the same second."""
    if refused:
        return random.uniform(*THROTTLE_WAITS), failures
    return min(RETRY_WAITS[1], RETRY_WAITS[0] * 2.0 ** min(failures, 16)) * random.uniform(1.0, 1.5), failures + 1


def answer_calls(calls: list[dict], messages: list[dict], out: pathlib.Path, task: str) -> bool:
    """Runs every tool call of one reply, appending each answer to ``messages``; whether one of them finished."""
    done = False
    for c in calls:
        # A malformed call or a failing lookup (bad JSON, a missing docs file, a timeout) is the agent's answer,
        # never the end of the episode.
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("the arguments must be a JSON object")
            answer, stop = call(c["function"]["name"], args, out, task)
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:  # JSONDecodeError is a ValueError
            answer, stop = f"error: {error}", False
        messages.append({"role": "tool", "tool_call_id": c["id"], "content": answer})
        done = done or stop
    return done


def endpoint_keys(endpoint: dict) -> list[str]:
    """The episode's keys, first the one it starts on: every key ``key_env`` names, from KEY_SLOT modulo their count,
    else the content of ``key_file``."""
    if "key_env" in endpoint:
        # Hosted keys: every episode of every run paces through one shared folder (NFS home), unless KEY_PACER says.
        if not is_anthropic(endpoint.get("url", "")):
            os.environ.setdefault("KEY_PACER", str(pathlib.Path.home() / ".cache" / "alloy" / "key-pacer"))
        pool = keys(endpoint["key_env"], dict(os.environ))
        start = int(os.environ.get("KEY_SLOT", "0")) % len(pool)
        return pool[start:] + pool[:start]
    return [pathlib.Path(endpoint["key_file"]).expanduser().read_text().strip()]


def cached_tokens(usage: dict) -> int:
    """The input tokens a reply read from the service's prompt cache (0 when the service does not say)."""
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def text(path: pathlib.Path) -> str:
    """A brief file without its copyright comment line (the model never sees it)."""
    return "".join(line for line in path.read_text().splitlines(keepends=True) if not line.startswith("<!--"))


def brief(task: str, config: str, tokens: int, output: int) -> str:
    """The first message: brief.md with the configuration's help; a feedback configuration swaps the blind sentence."""
    message = blind_brief(task, config, tokens, output)
    return message if config == base(config) else BLIND.sub(SCORED, message, count=1)


def blind_brief(task: str, config: str, tokens: int, output: int) -> str:
    help_text = text(STUDY / "briefs" / f"help-{family(config)}.md")
    if family(config) != base(config):
        extra = {"-facts": FACTS_HELP, "-nocheck": NOCHECK_HELP, "-raw": RAW_HELP}
        help_text = help_text.rstrip("\n") + "\n" + next(v for k, v in extra.items() if base(config).endswith(k))
    if config != base(config):
        help_text = help_text.rstrip("\n") + SCORE_HELP
    eval_tasks = {t["name"] for f in ("tasks.json", "e3/tasks.json") if (STUDY / f).is_file()
                  for t in json.loads((STUDY / f).read_text())}  # fmt: skip
    kernel = f"Eval tasks, task {task}" if task in eval_tasks else task  # dev kernels have their own SPEC section
    return (text(STUDY / "briefs" / "brief.md").lstrip("\n").replace("{KERNEL}", kernel)
            .replace("{LIMITS}", f"{tokens:,} tokens in total and {output:,} output tokens, no turn limit").replace("{HELP}", help_text))  # fmt: skip


def no_tool_outcome(
    messages: list[dict], streak: int, used: int, out_used: int, max_tokens: int, max_output: int
) -> str:
    """Handle a reply with no tool call: return an end reason, or append a nudge and return '' to continue."""
    if used >= max_tokens or out_used >= max_output:
        return "tokens"
    if streak > MAX_NO_TOOL_NUDGES:
        return "no tool call"
    messages.append({"role": "user", "content": NO_TOOL_NUDGE})
    return ""


def model_turn(endpoint: dict, pool: list[str], messages: list[dict], tools: list[dict],
               waits: list[float]) -> tuple[dict | None, str]:  # fmt: skip
    """The model's reply, or None and why the episode ends: a refusal no wait cures (a context overflow)."""
    body: dict = {"model": endpoint["model"], "messages": messages, "tools": tools}
    if endpoint.get("effort"):
        body["effort"] = endpoint["effort"]
    try:
        return chat(endpoint["url"], pool, body, waits), ""
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):  # a bad key: no run.json, so the episode runs again, not counted
            raise
        error.close()
        return None, f"http {error.code}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument(
        "config",
        choices=(
            "none",
            "tool",
            "docs",
            "docs-facts",
            "docs-score",
            "tool-score",
            "docs-facts-score",
            "tool-nocheck",
            "tool-raw",
        ),
    )
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--endpoint", type=pathlib.Path, required=True)
    parser.add_argument("--study", choices=tuple(STUDIES), default="tensix")
    # The HPCAgent-Bench paper's per-run budget (owner, 11-19), so runs and tooling can be reused; no turn limit.
    parser.add_argument("--tokens", type=int, default=50_000_000)
    parser.add_argument("--output", type=int, default=12_000_000)
    args = parser.parse_args()
    global STUDY, SEQUENCE_CHECK, RAW
    STUDY = STUDIES[args.study]
    SEQUENCE_CHECK = not args.config.endswith("-nocheck")
    RAW = args.config.endswith("-raw")
    endpoint = json.loads(args.endpoint.read_text())
    pool = endpoint_keys(endpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["AGENT_SUBMISSION"] = str(args.out)
    if base(args.config).endswith("-facts"):
        os.environ["DOCS_TREE"] = os.environ["FACTS_TREE"]
    messages: list[dict] = [{"role": "user", "content": brief(args.task, args.config, args.tokens, args.output)}]
    tools = tools_for(args.study, args.config)
    used, out_used, cached, turn, no_tool_streak, ended = 0, 0, 0, 0, 0, ""
    waits: list[float] = []
    with (args.out / "transcript.jsonl").open("w") as log:
        while True:
            reply, ended = model_turn(endpoint, pool, messages, tools, waits)
            if reply is None:
                break
            used += reply["usage"]["total_tokens"]
            out_used += reply["usage"]["completion_tokens"]
            cached += cached_tokens(reply["usage"])
            message = reply["choices"][0]["message"]
            log.write(json.dumps({"turn": turn, "usage": reply["usage"], "message": message}) + "\n")
            log.flush()  # a turn is on disk once it ends, so a watcher sees the episode move
            messages.append({k: message[k] for k in ("role", "content", "tool_calls") if message.get(k) is not None})
            calls = message.get("tool_calls") or []
            if not calls:
                no_tool_streak += 1
                ended = no_tool_outcome(messages, no_tool_streak, used, out_used, args.tokens, args.output)
                if ended:
                    break
                turn += 1
                continue
            no_tool_streak = 0
            if answer_calls(calls, messages, args.out, args.task):
                ended = "finish"
                break
            if used >= args.tokens or out_used >= args.output:
                ended = "tokens"
                break
            turn += 1
    summary = {"study": args.study, "task": args.task, "config": args.config, "model": endpoint["model"], "turns": turn + 1,
               "tokens": used, "output_tokens": out_used, "cached_input_tokens": cached, "ended": ended,
               "retries": len(waits), "retry_seconds": sum(waits)}  # fmt: skip
    (args.out / "run.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
