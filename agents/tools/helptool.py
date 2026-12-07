# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The two help tools of the agent study, behind one request form (fairness audit F4, F5): every request is a
command line, its answer is text capped at the same length, and both are logged to the submission folder.

    ask  ARGS...           # the Alloy ISA lookup: python -m alloy.isa ARGS (the `tool` configuration), log asks.log
    docs grep PATTERN [DIR]  # the tt-metal v0.63.0 source tree and docs (the `docs` configuration), log docs.log
    docs read PATH [FROM [TO]]
    docs ls [DIR]

ALLOY_REPO: the Alloy checkout at the frozen commit; TT_DOCS_TREE: the pinned tree (`docs fetch` builds it), or
DOCS_TREE: another vendor tree (the SoftHier study);
AGENT_SUBMISSION: the folder the log goes to (default: the working directory).
"""

import os
import pathlib
import shlex
import subprocess
import sys

#: Lines of an answer, the same for both tools.
CAP = 400
#: tt-metal v0.63.0 and the tt-llk commit it pins: the version the card runs (Daisytuner container 0.63.0).
TT_METAL_TAG = "v0.63.0"
TT_LLK_COMMIT = "da2f082eba309404a2c00ca9761c11438bff5f1f"
SPARSE = ["tt_metal/include", "tt_metal/api", "tt_metal/hw", "tt_metal/programming_examples", "tt_metal/kernels",
          "docs", "METALIUM_GUIDE.md", "tech_reports"]  # fmt: skip
#: Default tree snapshot for callers inspecting or overriding the module constant when env vars are unset.
TREE = pathlib.Path(
    os.environ.get("DOCS_TREE") or os.environ.get("TT_DOCS_TREE", pathlib.Path.home() / ".cache/tt-metal-v0.63.0")
)


def docs_tree() -> pathlib.Path:
    """Resolve the active vendor documentation tree dynamically from DOCS_TREE or TT_DOCS_TREE, else TREE."""
    env_tree = os.environ.get("DOCS_TREE") or os.environ.get("TT_DOCS_TREE")
    return pathlib.Path(env_tree) if env_tree else TREE


def capped(text: str) -> str:
    lines = text.splitlines()
    if len(lines) <= CAP:
        return text
    return "\n".join(lines[:CAP]) + f"\n... ({len(lines) - CAP} more lines; narrow the request)"


def log(name: str, request: list[str], answer: str) -> None:
    folder = pathlib.Path(os.environ.get("AGENT_SUBMISSION", "."))
    with (folder / name).open("a") as out:
        out.write(f"=== REQUEST: {' '.join(request)}\n{answer}\n\n")


def ask(args: list[str]) -> tuple[str, int]:
    repo = os.environ["ALLOY_REPO"]
    done = subprocess.run([sys.executable, "-m", "alloy.isa", *args], cwd=repo, capture_output=True, text=True,
                          check=False, timeout=600)  # fmt: skip
    return done.stdout + done.stderr, done.returncode


def run_git(*args: str, cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess[bytes]:
    """Run one git subcommand during pinned docs-tree checkout."""
    return subprocess.run(list(args), cwd=cwd, check=True, capture_output=True)


def fetch() -> str:
    """The pinned tree: tt-metal at the tag and tt-llk at its commit, sparse and without history."""
    tree = docs_tree()
    if (tree / "tt_metal").exists():
        return f"{tree} exists"
    run_git(
        "git",
        "clone",
        "--depth",
        "1",
        "--filter=blob:none",
        "--sparse",
        "--branch",
        TT_METAL_TAG,
        "https://github.com/tenstorrent/tt-metal",
        str(tree),
    )
    run_git("git", "sparse-checkout", "set", "--no-cone", *SPARSE, cwd=tree)
    llk = tree / "tt_metal/third_party/tt_llk"
    run_git("git", "init", "-q", str(llk))
    run_git("git", "remote", "add", "origin", "https://github.com/tenstorrent/tt-llk", cwd=llk)
    run_git("git", "fetch", "--depth", "1", "origin", TT_LLK_COMMIT, cwd=llk)
    run_git("git", "checkout", "-q", "FETCH_HEAD", cwd=llk)
    return f"{tree}: tt-metal {TT_METAL_TAG}, tt-llk {TT_LLK_COMMIT[:7]}"


def inside(path: str) -> pathlib.Path:
    tree = docs_tree()
    target = (tree / path).resolve()
    if tree.resolve() not in (target, *target.parents):
        raise ValueError(f"{path}: outside the documentation tree")
    return target


USAGE = "docs grep PATTERN [DIR] | docs read PATH [FROM [TO]] | docs ls [DIR]"
#: grep options an agent may pass: -i and -w kept, the ones docs always applies (-r, -R, -n, -E) dropped.
GREP_KEPT = {"-i", "-w"}


def docs_request(args: dict) -> list[str]:
    """The command line of one `docs` call. Models invent argument shapes (oss120b, E3 12-02: 73% of its calls), each
    read as the command it names: {"args": "matmul"} and {"query" or "pattern", "path"} grep, {"path", "from", "to"}
    reads, {"path"} or {"ls"} lists."""
    words = shlex.split(str(args.get("args") or ""))
    if words and words[0] in ("grep", "read", "ls", "fetch"):
        return words
    path = [str(args["path"])] if args.get("path") else []
    query = " ".join(words) or str(args.get("query") or args.get("pattern") or "")
    if query:
        return ["grep", query, *path]
    if "from" in args or "to" in args:
        return ["read", *path, str(args.get("from") or 1), *([str(args["to"])] if "to" in args else [])]
    return ["ls", *path] if path or "ls" in args else []


def request(name: str, args: dict) -> list[str]:
    """The command line of one `ask` (its "args" as typed) or `docs` call (:func:`docs_request`)."""
    return shlex.split(str(args.get("args") or "")) if name == "ask" else docs_request(args)


def relative(text: str) -> str:
    return text.replace(str(docs_tree().resolve()) + "/", "")


def grep(args: list[str]) -> tuple[str, int]:
    """grep PATTERN [DIR] with -i and -w kept, the other options dropped (docs always runs -rnE)."""
    words = [a for a in args if not a.startswith("-") or a == "-"]
    if len(words) not in (1, 2):
        return USAGE, 64
    flags = sorted(GREP_KEPT.intersection(args))
    done = subprocess.run(["grep", "-rnI", *flags, "--exclude-dir=.git", "-E", "--", words[0],
                           str(inside(words[1] if len(words) == 2 else "."))], capture_output=True, text=True,
                          check=False)  # fmt: skip
    if done.returncode > 1:  # a bad pattern or a missing DIR: say so, not "no match"
        return "error: " + relative(done.stderr), 2
    return relative(done.stdout) or "no match", 0


def read(args: list[str]) -> tuple[str, int]:
    """read PATH [FROM [TO]]: the lines, numbered; read of a directory: its entries, as ls (qwen38 read a page
    directory, beverin 12-06)."""
    if not 1 <= len(args) <= 3:
        return USAGE, 64
    if inside(args[0]).is_dir():
        return ls(args[:1])
    lines = inside(args[0]).read_text(errors="replace").splitlines()
    first = int(args[1]) if len(args) > 1 else 1
    last = int(args[2]) if len(args) > 2 else len(lines)
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(max(first, 1), min(last, len(lines)) + 1)), 0


def ls(args: list[str]) -> tuple[str, int]:
    """ls [DIR]: its entries; ls of a page: the page."""
    if len(args) > 1:
        return USAGE, 64
    where = inside(args[0] if args else ".")
    if where.is_file():
        return read(args)
    return "\n".join(sorted(p.name + ("/" if p.is_dir() else "") for p in where.iterdir() if p.name != ".git")), 0


def docs(args: list[str]) -> tuple[str, int]:
    commands = {"grep": grep, "read": read, "ls": ls}  # no fetch: an agent's clone would end its episode
    return commands[args[0]](args[1:]) if args and args[0] in commands else (USAGE, 64)


def main() -> int:
    tool, args = sys.argv[1], sys.argv[2:]  # the launchers ask and docs pass their name
    try:
        answer, code = ask(args) if tool == "ask" else (fetch(), 0) if args == ["fetch"] else docs(args)
    except (ValueError, OSError) as err:  # a path outside the tree, a missing file: an answer, not a crash
        answer, code = f"error: {err}", 2
    answer = capped(answer)
    log("asks.log" if tool == "ask" else "docs.log", args, answer)
    print(answer)
    return code


if __name__ == "__main__":
    sys.exit(main())
