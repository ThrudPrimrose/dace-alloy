# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-check of run_agent.call: shared reads, folder writes, refusals, per study (python agents/test_run_agent.py)."""

import contextlib
import http.server
import io
import json
import os
import pathlib
import socket
import sys
import tempfile
import threading
import time

import run_agent as r

out = pathlib.Path(tempfile.mkdtemp())
assert "tsvc_2_va" in r.call("read_file", {"path": "agents/tasks.json"}, out)[0]
assert r.call("write_file", {"path": "compute.cpp", "content": "x"}, out)[0] == "wrote compute.cpp"
assert r.call("write_file", {"path": "../escape", "content": "x"}, out)[0].startswith("error")
assert r.call("read_file", {"path": "/etc/passwd"}, out)[0].startswith("error")
assert r.call("list_files", {}, out)[0] == "compute.cpp"
assert r.call("finish", {"summary": "s"}, out) == ("done", True)
r.STUDY = r.STUDIES["softhier"]
assert "gemm64" in r.call("read_file", {"path": "tasks.json"}, out)[0]
assert "alloy_kernel" in r.call("read_file", {"path": "SPEC.md"}, out)[0]
prior_image = os.environ.pop("SOFTHIER_IMAGE", None)
assert "build_check" not in {t["function"]["name"] for t in r.tools_for("softhier", "tool")}
os.environ["SOFTHIER_IMAGE"] = "/tmp/softhier-v1.sif"
# Reproducer: blind episodes (frozen E3 protocol 12-01). Every configuration had a `run` tool answering correctness and
# simulated time; docs and tool now get build_check (compile only), none no tool beyond the files.
names = {
    config: {t["function"]["name"] for t in r.tools_for("softhier", config)} for config in ("none", "docs", "tool")
}
assert names == {"none": {"list_files", "read_file", "write_file", "finish"},
                 "docs": {"list_files", "read_file", "write_file", "finish", "docs", "build_check"},
                 "tool": {"list_files", "read_file", "write_file", "finish", "ask", "build_check"}}, names  # fmt: skip
assert not any("run" in r.STUDIES["softhier"].joinpath("briefs", f).read_text().split("`")
               for f in ("brief.md", "help-none.md", "help-docs.md", "help-tool.md")), "no brief offers a run tool"  # fmt: skip
if prior_image is None:
    os.environ.pop("SOFTHIER_IMAGE", None)
else:
    os.environ["SOFTHIER_IMAGE"] = prior_image
# A malformed call or a failing docs lookup is an answer to the agent, not the end of its episode.
r.helptool.TREE = out
bad = [{"id": "1", "function": {"name": "write_file", "arguments": "{not json"}},
       {"id": "2", "function": {"name": "docs", "arguments": json.dumps({"args": "read missing.md"})}},
       {"id": "3", "function": {"name": "docs", "arguments": json.dumps({"args": 'grep "unclosed'})}},
       {"id": "4", "function": {"name": "read_file", "arguments": "[1]"}}]  # fmt: skip
answers: list[dict] = []
assert r.answer_calls(bad, answers, out, "e3_gemm") is False
assert [a["content"].startswith("error:") for a in answers] == [True] * 4, answers
# Reproducer: `docs fetch` cloned the tt-metal tree from inside an episode, and a failed clone ended it.
assert r.call("docs", {"args": "fetch"}, out)[0].startswith("docs grep PATTERN"), "only the launcher fetches the tree"
# Reproducer (E3 12-02): 73% of oss120b's docs calls got only the usage line: bare keywords, grep with -i/-R/-n, and
# invented argument shapes. Each now runs the command it names; a bad pattern is an error, not "no match".
(out / "pages").mkdir()
(out / "pages" / "matmul.md").write_text("matmul_tiles(cb0)\n")
docs_calls = {
    "bare keyword": ({"args": "matmul_tiles", "path": ""}, "pages/matmul.md:1:matmul_tiles(cb0)"),
    "grep flags": ({"args": "grep -i -R -n MATMUL_TILES pages"}, "pages/matmul.md:1:matmul_tiles(cb0)"),
    "query and path": ({"path": "pages", "query": "matmul", "max_results": 20}, "pages/matmul.md:1:matmul_tiles(cb0)"),
    "pattern and path": ({"path": "pages", "pattern": "cb0"}, "pages/matmul.md:1:matmul_tiles(cb0)"),
    "path from to": ({"path": "pages/matmul.md", "from": 1, "to": 1}, "1: matmul_tiles(cb0)"),
    "path alone": ({"path": "pages", "depth": 2}, "matmul.md"),
    "ls of a page": ({"args": "ls pages/matmul.md"}, "1: matmul_tiles(cb0)"),
}
for case, (call_args, expected) in docs_calls.items():
    assert r.call("docs", call_args, out)[0].strip() == expected, (case, r.call("docs", call_args, out)[0])
assert r.call("docs", {"args": "grep UNPACK(( pages"}, out)[0].startswith("error:"), "a bad pattern is no 'no match'"
assert r.call("docs", {}, out)[0].startswith("docs grep PATTERN"), "an empty call gets the usage line"

# E3: the SoftHier study's four kernels are readable and briefed as eval tasks.
assert "e3_graupel" in r.call("read_file", {"path": "e3/tasks.json"}, out)[0]
assert "Eval tasks, task e3_gemm" in r.brief("e3_gemm", "none", 2_500_000, 1_000_000)

# Hosted keys: NAME* takes NAME, then NAME_<n> by n; a repeated key, an empty or unrelated name is dropped.
environ = {"K_2": "c", "K": "a", "K_0": "a", "K_10": "d", "K_1": "", "K_OLD": "x", "OTHER": "y"}
assert r.keys("K*", environ) == ["a", "c", "d"]
assert r.keys("K_2,K", environ) == ["c", "a"]
try:
    r.keys("NONE*", environ)
    raise AssertionError("no key set must stop the episode before its first request")
except SystemExit:
    pass

# A throttled request (429) waits and is sent again; the episode never sees it.
replies: list[int | bytes] = [429, 200]


seen: list[tuple[str, int]] = []  # (key, client port) of every request


class Throttled(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, as the hosted service

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        seen.append((self.headers["Authorization"].removeprefix("Bearer "), self.client_address[1]))
        status = replies.pop(0)
        body = status if isinstance(status, bytes) else json.dumps({"ok": status}).encode()
        self.send_response(200 if isinstance(status, bytes) else status)  # bytes: a 200 with that body
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Throttled)  # a kept-alive client holds one thread
threading.Thread(target=server.serve_forever, daemon=True).start()
r.RETRY_WAITS = (0.01, 0.01)
r.THROTTLE_WAITS = (0.01, 0.015)
waits: list[float] = []
stderr = io.StringIO()
with contextlib.redirect_stderr(stderr):
    assert r.chat(f"http://127.0.0.1:{server.server_port}", ["k"], {}, waits) == {"ok": 200}
assert len(waits) == 1 and 0.01 <= waits[0] <= 0.015 and not replies  # THROTTLE_WAITS
# Each wait is logged, so e3.sh tells a throttled job (resubmitted) from a crashed one.
assert stderr.getvalue() == 'retry: HTTP 429 {"ok": 429}, waiting 0 s\n', stderr.getvalue()  # with the reason

# A failure's wait doubles over one request's failures, not the episode's: after 10 earlier retries a new 503 waits
# the base wait again (counted over the episode, every later wait was the cap and oss120b stalled, 12-01).
replies.extend([503, 200])
r.RETRY_WAITS = (0.01, 1.0)
waits = [600.0] * 10
with contextlib.redirect_stderr(io.StringIO()):
    assert r.chat(f"http://127.0.0.1:{server.server_port}", ["k"], {}, waits) == {"ok": 200}
assert waits[:10] == [600.0] * 10 and 0.01 <= waits[10] <= 0.015, waits

# A 200 whose body is no JSON (a proxy's error page, a cut reply) is sent again, not the episode's crash.
replies.extend([b"<html>proxy error</html>", 200])
stderr = io.StringIO()
waits = []
with contextlib.redirect_stderr(stderr):
    assert r.chat(f"http://127.0.0.1:{server.server_port}", ["k"], {}, waits) == {"ok": 200}
assert stderr.getvalue().startswith("retry: JSONDecodeError"), stderr.getvalue()

# Episodes refused in the same second come back spread over THROTTLE_WAITS (a per-minute limit refused them).
r.THROTTLE_WAITS = (1.0, 1.5)
r.time.sleep = lambda seconds: None
spread: list[float] = []
for _ in range(20):
    replies.extend([429, 200])
    with contextlib.redirect_stderr(io.StringIO()):
        r.chat(f"http://127.0.0.1:{server.server_port}", ["k"], {}, spread)
assert min(spread) >= 1.0 and max(spread) <= 1.5 and len(set(spread)) == 20, spread
# A throttled request never waits longer than THROTTLE_WAITS, however many rounds every key refuses: the exponential
# wait starved models with long turns while oss120b took every freed slot (glm53: 2 turns in 10 min, 12-02). A 5xx
# still doubles.
storm: list[float] = []
replies.extend([429] * 12 + [200])
with contextlib.redirect_stderr(io.StringIO()):
    r.chat(f"http://127.0.0.1:{server.server_port}", ["k"], {}, storm)
assert len(storm) == 12 and max(storm) <= 1.5, storm
r.RETRY_WAITS = (1.0, 64.0)
failing: list[float] = []
replies.extend([503] * 4 + [200])
with contextlib.redirect_stderr(io.StringIO()):
    r.chat(f"http://127.0.0.1:{server.server_port}", ["k"], {}, failing)
assert failing[3] >= 8.0, failing
r.time.sleep = time.sleep
r.RETRY_WAITS = (0.01, 1.0)

# A lost connection (here refused: nothing listens yet) logs its reason, so a run's logs tell a refusing proxy from a
# dropped reply (oss120b on ault, 12-01, logged only "URLError"); once the server is up the request goes through.
probe = socket.socket()
probe.bind(("127.0.0.1", 0))
late_port = probe.getsockname()[1]
probe.close()
late: list[http.server.HTTPServer] = []
replies.append(200)


def serve_late() -> None:
    late.append(http.server.ThreadingHTTPServer(("127.0.0.1", late_port), Throttled))
    late[0].serve_forever()


r.RETRY_WAITS = (1.0, 1.0)
waits = []
stderr = io.StringIO()
threading.Timer(0.3, serve_late).start()  # after the first request, within its 1 s wait
with contextlib.redirect_stderr(stderr):
    assert r.chat(f"http://127.0.0.1:{late_port}", ["k"], {}, waits) == {"ok": 200}
late[0].shutdown()
late[0].server_close()
assert stderr.getvalue().startswith("retry: ConnectionRefusedError [Errno 111] Connection refused, waiting"), (
    stderr.getvalue()
)

# A key the service throttles hands the request to the next key at once, without a wait; the episode stays on the key
# that answered (12-02: an episode pinned to a throttled key waited while another key had room).
r.RETRY_WAITS = (1.0, 1.0)
replies.extend([429, 200, 200])
seen.clear()
pool = ["a", "b", "c"]
waits = []
with contextlib.redirect_stderr(io.StringIO()):
    assert r.chat(f"http://127.0.0.1:{server.server_port}", pool, {}, waits) == {"ok": 200}
    assert r.chat(f"http://127.0.0.1:{server.server_port}", pool, {}, waits) == {"ok": 200}
assert [key for key, _ in seen] == ["a", "b", "b"] and not waits, (seen, waits)
# Only when every key refused does the request wait, once per round of keys.
replies.extend([429, 429, 429, 200])
seen.clear()
r.RETRY_WAITS = r.THROTTLE_WAITS = (0.01, 0.01)
with contextlib.redirect_stderr(io.StringIO()):
    assert r.chat(f"http://127.0.0.1:{server.server_port}", pool, {}, waits) == {"ok": 200}
assert [key for key, _ in seen] == ["b", "c", "a", "b"] and len(waits) == 1, (seen, waits)
# Requests share one connection: one tunnel per episode, not one per request (12-02: the proxy refused tunnels, 503).
assert len({port for _, port in seen}) == 1, seen
# A connection the far end closed while idle (a proxy's idle tunnel) is opened again without a wait.
idle, far = socket.socketpair()
far.close()
r.CONNECTIONS[f"http://127.0.0.1:{server.server_port}"].sock.close()
r.CONNECTIONS[f"http://127.0.0.1:{server.server_port}"].sock = idle
replies.append(200)
waits = []
with contextlib.redirect_stderr(io.StringIO()):
    assert r.chat(f"http://127.0.0.1:{server.server_port}", ["k"], {}, waits) == {"ok": 200}
assert not waits, waits

# Through https_proxy: requests share one CONNECT tunnel; a tunnel the proxy refuses (503, the ETH proxy on 12-01/02)
# waits and is asked for again.
tunnels: list[int] = []  # the status of every CONNECT, in order
refuse_tunnels = [503]


def tunnel(client: socket.socket) -> None:
    request = client.recv(4096).decode()
    if refuse_tunnels:
        tunnels.append(refuse_tunnels.pop(0))
        client.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
        client.close()
        return
    tunnels.append(200)
    host, port = request.split()[1].rsplit(":", 1)
    upstream = socket.create_connection((host, int(port)))
    client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
    for a, b in ((client, upstream), (upstream, client)):
        threading.Thread(
            target=lambda a=a, b=b: [b.sendall(d) for d in iter(lambda: a.recv(65536), b"")], daemon=True
        ).start()


proxy = socket.create_server(("127.0.0.1", 0))
threading.Thread(target=lambda: [tunnel(proxy.accept()[0]) for _ in iter(int, 1)], daemon=True).start()
os.environ["http_proxy"] = f"http://127.0.0.1:{proxy.getsockname()[1]}"
os.environ["no_proxy"] = ""
via = f"http://localhost:{server.server_port}"  # a host name the proxy map applies to
replies.extend([200, 200, 200])
waits = []
with contextlib.redirect_stderr(io.StringIO()) as stderr:
    for _ in range(3):
        assert r.chat(via, ["k"], {}, waits) == {"ok": 200}
assert tunnels == [503, 200] and len(waits) == 1, (tunnels, waits)
assert "Tunnel connection failed: 503" in stderr.getvalue(), stderr.getvalue()
del os.environ["http_proxy"], os.environ["no_proxy"]

# A refusal no wait cures (400: a context overflow) ends the episode with its run.json, so a rerun keeps it.
replies.append(400)
endpoint = out / "endpoint.json"
endpoint.write_text(json.dumps({"url": f"http://127.0.0.1:{server.server_port}", "model": "m", "key_env": "K*"}))
os.environ["K"] = "a"
os.environ["KEY_PACER"] = str(out / "pacer-episode")  # hosted keys pace; never the real home
episode = out / "episode"
sys.argv = ["run_agent.py", "e3_gemm", "none", str(episode), "--study", "softhier", "--endpoint", str(endpoint)]
with contextlib.redirect_stdout(io.StringIO()):
    assert r.main() == 0
assert json.loads((episode / "run.json").read_text())["ended"] == "http 400"
# A refused key (401) writes no run.json: the episode is not counted as finished and runs again.
replies.append(401)
key_refused = out / "key-refused"
sys.argv[3] = str(key_refused)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        r.main()
    raise AssertionError("a refused key must not end the episode as finished")
except r.urllib.error.HTTPError as error:
    assert error.code == 401
    error.close()
assert not (key_refused / "run.json").exists()
server.shutdown()
server.server_close()

# Reproducer: SoftHier host.py extract_errors must keep ld's 'undefined reference' lines (no 'error' substring).
sys.path.insert(0, str(r.HERE / "softhier"))
import host as softhier_host

ld_stderr = (
    "/tmp/cc123.o: in function `alloy_kernel':\n"
    "kernel.c:18: undefined reference to `expf'\n"
    "collect2: error: ld returned 1 exit status\n"
)
extracted = softhier_host.extract_errors(ld_stderr)
assert "undefined reference to `expf'" in extracted and "collect2: error:" in extracted, extracted

# The feedback configurations (12-05): docs-score and tool-score add `score` to their base configuration's tools and
# swap only the brief's blind sentence; the blind configurations keep their tools and brief.
r.STUDY = r.STUDIES["softhier"]
os.environ["SOFTHIER_IMAGE"] = "/tmp/softhier-v1.sif"
for config in ("docs", "tool"):
    blind = {t["function"]["name"] for t in r.tools_for("softhier", config)}
    assert {t["function"]["name"] for t in r.tools_for("softhier", f"{config}-score")} == blind | {"score"}
    assert "score" not in blind
    assert r.BLIND.search(r.brief("e3_gemm", config, 2_500_000, 1_000_000))
    scored_brief = r.brief("e3_gemm", f"{config}-score", 2_500_000, 1_000_000)
    assert not r.BLIND.search(scored_brief) and r.SCORED in scored_brief and "speedup_vs_expert" in scored_brief
# The score inputs differ from the graded ones, and a score never leaves a verdict in the folder.
gemm = softhier_host.TASKS["e3_gemm"]
assert softhier_host.inputs(gemm, softhier_host.SCORE_SEED) != softhier_host.inputs(gemm)
empty = out / "score-empty"
empty.mkdir()
answer = softhier_host.score("e3_gemm", empty)
assert answer["correct"] is False and answer["error"] == "no kernel.c" and answer["speedup_vs_expert"] is None, answer
assert not (empty / "verdict.json").exists()

# Reproducer: helptool.docs_tree resolves DOCS_TREE dynamically after module import.
prior_docs = os.environ.get("DOCS_TREE")
dyn_dir = out / "dyn-docs"
dyn_dir.mkdir()
(dyn_dir / "index.md").write_text("hello-dyn\n")
os.environ["DOCS_TREE"] = str(dyn_dir)
try:
    text, rc = r.helptool.docs(["read", "index.md"])
    assert rc == 0 and "hello-dyn" in text, (rc, text)
    (dyn_dir / "page").mkdir()  # read of a page directory lists it, never IsADirectoryError (qwen38, 12-06)
    (dyn_dir / "page" / "a.md").write_text("a\n")
    text, rc = r.helptool.docs(["read", "page"])
    assert rc == 0 and text == "a.md", (rc, text)
finally:
    if prior_docs is None:
        os.environ.pop("DOCS_TREE", None)
    else:
        os.environ["DOCS_TREE"] = prior_docs

# Reproducer: Blackhole E3 stages the 4 frozen E3 kernels and grades them via tensix/agents/host.py.
tensix_e3 = json.loads((r.STUDIES["tensix"] / "e3" / "tasks.json").read_text())
assert [t["name"] for t in tensix_e3] == ["e3_gemm", "e3_dual_gemm", "e3_attention", "e3_graupel"], tensix_e3
r.STUDY = r.STUDIES["tensix"]
assert "Eval tasks, task e3_gemm" in r.brief("e3_gemm", "none", 2_500_000, 1_000_000)
sys.path.insert(0, str(r.STUDIES["tensix"]))
import importlib.util

spec = importlib.util.spec_from_file_location("tensix_host", r.STUDIES["tensix"] / "host.py")
assert spec is not None and spec.loader is not None
tensix_host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tensix_host)
assert {"e3_gemm", "e3_dual_gemm", "e3_attention", "e3_graupel"} <= set(tensix_host.TASKS)
state_vals, ref_vals = tensix_host.e3_graupel_data()
assert len(state_vals) == 9 * 1024 and len(ref_vals) == 36 * 1024

# The pacer: every episode on the keys takes a send slot under one lock, at most PER_MINUTE per key per minute, and
# sleeps when every key is full. The service counts refused requests too, so episodes retrying full keys kept them
# full and no model got a turn through for 15 min (12-02); keys are stored only as hashes.
pacer = out / "pacer"
r.PER_MINUTE = 2
sent = [r.pace(["a", "b"], pacer) for _ in range(4)]  # each send: its key and the concurrency slot it holds
assert [send[0] for send in sent] == ["a", "a", "b", "b"]
for send in sent:
    send[1].close()
assert "a" not in (pacer / "sends.json").read_text().replace('"a', "").split('"')  # no key in clear


key, wait, slot = r.take_send(["a", "b"], pacer)
# a fifth send in the minute waits for the oldest to leave
assert key is None and slot is None and 59.0 <= wait <= 60.0, (key, wait)
# A 429 holds its key for the Retry-After; the request goes to a key with room, without a wait in the log.
r.PER_MINUTE = 14
os.environ["KEY_PACER"] = str(out / "pacer2")
replies.extend([b"", 200])
replies[-2] = 429
seen.clear()
waits = []
with contextlib.redirect_stderr(io.StringIO()):
    assert r.chat(f"http://127.0.0.1:{server.server_port}", ["a", "b"], {}, waits) == {"ok": 200}
assert [key for key, _ in seen] == ["a", "b"] and not waits, (seen, waits)
del os.environ["KEY_PACER"]

# A write_file without content (a patch or line range in its place, oss120b on 12-02) is refused and leaves the file:
# it wrote "" and wiped kernel.c in 4 SoftHier episodes.
kept = out / "kept"
kept.mkdir()
(kept / "kernel.c").write_text("int x;\n")
answer, _ = r.call("write_file", {"path": "kernel.c", "patch": "@@ -1 +1 @@"}, kept)
assert answer.startswith("error: write_file takes content") and (kept / "kernel.c").read_text() == "int x;\n", answer
assert (
    r.call("write_file", {"path": "kernel.c", "content": ""}, kept)[0] == "wrote kernel.c"
)  # an empty file, asked for

# Reproducer: Blackhole offline build_check exposes identical build_check tool to docs and tool (never none), and
# builds the three kernels as tt-metal 0.63's JIT does: genfiles' generated sources, the firmware wrappers
# (brisck.cc, ncrisck.cc, trisck.cc) with -Werror. Hand-written include rules rejected transc_log_wide-sonnet-none,
# which compiled on the card (12-02); agents/tensix/agents/test_build_check.sh checks the real image against the card.
prior_tt_img = os.environ.pop("TENSIX_IMAGE", None)
prior_tt_home = os.environ.pop("TT_METAL_HOME", None)
prior_tt_cxx = os.environ.pop("TT_RISCV_CXX", None)
try:
    assert "build_check" not in {t["function"]["name"] for t in r.tools_for("tensix", "tool")}
    os.environ["TENSIX_IMAGE"] = "/tmp/tt-metal-0.63.0.sif"
    tt_names = {cfg: {t["function"]["name"] for t in r.tools_for("tensix", cfg)} for cfg in ("none", "docs", "tool")}
    assert tt_names == {
        "none": {"list_files", "read_file", "write_file", "finish"},
        "docs": {"list_files", "read_file", "write_file", "finish", "docs", "build_check"},
        "tool": {"list_files", "read_file", "write_file", "finish", "ask", "build_check"},
    }, tt_names

    bc_spec = importlib.util.spec_from_file_location("tensix_build_check", r.STUDIES["tensix"] / "build_check.py")
    assert bc_spec is not None and bc_spec.loader is not None
    tt_bc = importlib.util.module_from_spec(bc_spec)
    bc_spec.loader.exec_module(tt_bc)

    sub = out / "tt-sub"
    sub.mkdir()
    (sub / "config.json").write_text(json.dumps({"fp32_dest_acc_en": True, "math_fidelity": "HiFi4"}))
    (sub / "reader.cpp").write_text('#include "api/dataflow/dataflow_api.h"\nvoid kernel_main() {}\n')
    (sub / "writer.cpp").write_text('#include "dataflow_api.h"\nvoid kernel_main() {}\n')
    assert tt_bc.check("e3_gemm", sub) == "build: missing compute.cpp"
    (sub / "compute.cpp").write_text("namespace NAMESPACE { void MAIN {} }\n")

    # Stub compiler and tt-metal tree: each of the 5 cores builds its firmware wrapper against the generated files.
    fake_metal = out / "tt-metal-0.63"
    (fake_metal / "tt_metal" / "hw" / "firmware" / "src" / "tt-1xx").mkdir(parents=True)
    invocations = out / "tt-cxx-invocations.log"
    fake_cxx = out / "riscv32-tt-elf-g++"
    fake_cxx.write_text(f'#!/bin/sh\necho "$*" >> "{invocations}"\ncat ../chlkc_math.cpp ../kernel_includes.hpp '
                        f'>> "{invocations}" 2>/dev/null\nexit 0\n')  # fmt: skip
    fake_cxx.chmod(0o755)
    os.environ["TT_METAL_HOME"] = str(fake_metal)
    os.environ["TT_RISCV_CXX"] = str(fake_cxx)
    os.environ.pop("TENSIX_IMAGE", None)
    assert tt_bc.check("e3_gemm", sub) == "build ok"
    logged = invocations.read_text()
    lines = [ln for ln in logged.splitlines() if ln.startswith("-O")]
    assert len(lines) == 5 and all("-Werror" in ln and "-mcpu=tt-bh" in ln and "-DARCH_BLACKHOLE" in ln for ln in lines)
    for wrapper, define in (("brisck.cc", "-DCOMPILE_FOR_BRISC"), ("ncrisck.cc", "-DCOMPILE_FOR_NCRISC"),
                            ("trisck.cc", "-DUCK_CHLKC_UNPACK"), ("trisck.cc", "-DUCK_CHLKC_MATH"),
                            ("trisck.cc", "-DUCK_CHLKC_PACK")):  # fmt: skip
        assert any(wrapper in ln and define in ln for ln in lines), (wrapper, define)
    assert f'#define TRISC_MATH\n#include "defines_generated.h"\n#include "{(sub / "compute.cpp").resolve()}"' in logged
    assert f'#include "{(sub / "reader.cpp").resolve()}"' in logged
    # A failing core's compiler error reaches the agent.
    fake_cxx.write_text("#!/bin/sh\necho \"compute.cpp:3:5: error: 'cb_wait_frontt' was not declared\" >&2\nexit 1\n")
    assert "error: 'cb_wait_frontt' was not declared" in tt_bc.check("e3_gemm", sub)
    fake_cxx.write_text("#!/bin/sh\nexit 0\n")
    # Via run_agent.call directly:
    assert r.call("build_check", {}, sub, "e3_gemm") == ("build ok", False)
finally:
    for env_k, env_v in (
        ("TENSIX_IMAGE", prior_tt_img),
        ("TT_METAL_HOME", prior_tt_home),
        ("TT_RISCV_CXX", prior_tt_cxx),
    ):
        if env_v is None:
            os.environ.pop(env_k, None)
        else:
            os.environ[env_k] = env_v

# The accelerator studies (gh200, mi300a, avx512): the same frozen E3 tasks, build_check in docs and tool only when the
# target's image is set, docs naming the target, and a brief without its copyright comment.
prior_nv = os.environ.pop("NVIDIA_IMAGE", None)
try:
    for study in ("gh200", "mi300a", "avx512"):
        r.STUDY = r.STUDIES[study]
        assert [t["name"] for t in json.loads((r.STUDY / "tasks.json").read_text())] == [
            "e3_gemm", "e3_dual_gemm", "e3_attention", "e3_graupel"]  # fmt: skip
        text_of_brief = r.brief("e3_attention", "docs", 2_500_000, 1_000_000)
        assert text_of_brief.startswith("# Brief") and "Eval tasks, task e3_attention" in text_of_brief
        assert r.ACCEL[study][0] in text_of_brief and "<!--" not in text_of_brief
    r.STUDY = r.STUDIES["gh200"]
    assert "build_check" not in {t["function"]["name"] for t in r.tools_for("gh200", "tool")}
    assert r.call("build_check", {}, out, "e3_gemm")[0].startswith("error: NVIDIA_IMAGE is not set")
    os.environ["NVIDIA_IMAGE"] = "/tmp/nvidia.sif"
    gpu_names = {cfg: {t["function"]["name"] for t in r.tools_for("gh200", cfg)} for cfg in ("none", "docs", "tool")}
    assert gpu_names == {
        "none": {"list_files", "read_file", "write_file", "finish"},
        "docs": {"list_files", "read_file", "write_file", "finish", "docs", "build_check"},
        "tool": {"list_files", "read_file", "write_file", "finish", "ask", "build_check"},
    }, gpu_names
    docs_tool = next(t for t in r.tools_for("gh200", "docs") if t["function"]["name"] == "docs")
    assert "sm_90a" in docs_tool["function"]["description"]
finally:
    if prior_nv is None:
        os.environ.pop("NVIDIA_IMAGE", None)
    else:
        os.environ["NVIDIA_IMAGE"] = prior_nv
accel_spec = importlib.util.spec_from_file_location("accel_host", r.HERE / "accel" / "host.py")
assert accel_spec is not None and accel_spec.loader is not None
accel_host = importlib.util.module_from_spec(accel_spec)
accel_spec.loader.exec_module(accel_host)
empty = out / "accel-empty"
empty.mkdir()
assert accel_host.check("mi300a", "e3_gemm", empty) == "build: no kernel.hip"
assert accel_host.check("avx512", "e3_nope", empty) == "build: unknown task e3_nope"
assert accel_host.sizes("dual_gemm") == ([2 * 4096 * 4096] * 3, 4 * 4096 * 4096, 4096)
# graupel is timed against ICON's own Fortran where vendor/TARGET has it, GEMM against the vendor library's call.
assert accel_host.baseline("gh200", "graupel").name == "graupel.f90"
assert accel_host.baseline("mi300a", "graupel").resolve() == accel_host.baseline("avx512", "graupel").resolve()
assert accel_host.baseline("gh200", "dual_gemm").name == "dual_gemm.cu"

# build_check runs in the same image on ault (singularity, bound paths) and on beverin (a CE EDF step, its own mounts).
ault_argv = r.in_image("/x/rocm72.sif", [pathlib.Path("/s/out"), pathlib.Path("/s/alloy")], ["python3", "host.py"])
assert ault_argv == ["singularity", "exec", "-B", "/s/out:/s/out", "-B", "/s/alloy:/s/alloy", "/x/rocm72.sif",
                     "python3", "host.py"], ault_argv  # fmt: skip
beverin_argv = r.in_image("/c/edf/rocm72.toml", [pathlib.Path("/c/out")], ["python3", "host.py"])
assert beverin_argv == ["srun", "--overlap", "--ntasks=1", "--cpus-per-task=1", "--environment=/c/edf/rocm72.toml",
                        "python3", "host.py"], beverin_argv  # fmt: skip

print("ok")
