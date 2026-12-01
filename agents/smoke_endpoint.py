# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scripted OpenAI-compatible endpoint for the E3 smoke run: no model, so the launch, the keys, the throttle wait,
the tools and the judge are tested end to end before a hosted run spends tokens.

    python3 agents/smoke_endpoint.py PORT LOG        # serves http://<host>:PORT/v1/chat/completions

Every episode writes the scalar reference kernel of its SoftHier task (host.py reference), calls `build_check` when
the configuration has it, then `finish`, so a correct pipeline grades every episode ok. The first request of the
process is answered 429 to exercise the runner's throttle wait. LOG gets one JSON line per request: the bearer key
and the episode's task.
"""

import http.server
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "softhier"))
import host

#: Whether the next request is the process's first (answered 429).
FIRST = [True]


def call(name: str, arguments: dict) -> dict:
    """One assistant message calling tool ``name``."""
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": f"call-{name}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}]}  # fmt: skip


def reply(body: dict) -> dict:
    """The scripted next message of the episode ``body`` continues."""
    task = next(name for name in re.findall(r"task (\w+)", body["messages"][0]["content"]) if name in host.TASKS)
    turns = sum(message["role"] == "assistant" for message in body["messages"])
    tools = {tool["function"]["name"] for tool in body.get("tools", [])}
    steps = [call("write_file", {"path": "kernel.c", "content": host.reference_kernel(host.TASKS[task])})]
    steps += [call("build_check", {})] if "build_check" in tools else []
    message = steps[turns] if turns < len(steps) else call("finish", {"summary": "reference kernel"})
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
             "prompt_tokens_details": {"cached_tokens": 800 if turns else 0}}  # fmt: skip
    return {"choices": [{"message": message}], "usage": usage, "task": task}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if FIRST[0]:
            FIRST[0] = False
            self.send_response(429)
            self.end_headers()
            return
        answer = reply(body)
        with open(sys.argv[2], "a") as log:
            log.write(
                json.dumps({"key": self.headers["Authorization"].removeprefix("Bearer "), "task": answer["task"]})
                + "\n"
            )
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), Handler).serve_forever()
