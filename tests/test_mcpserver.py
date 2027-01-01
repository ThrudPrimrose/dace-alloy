# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
import asyncio
import pathlib

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from alloy import api, mcpserver
from alloy.mode import Mode
from helpers import REDUCTIONS, gcc_only


def call(name: str, arguments: dict[str, object]) -> object:
    return asyncio.run(mcpserver.server.call_tool(name, arguments))


def test_an_isa_query_the_cli_refuses_is_the_callers_error() -> None:
    with pytest.raises(ToolError, match="alloy_isa"):
        call("alloy_isa", {"command": "lookup", "arguments": ["avx2", "no_such_op", "f64"]})


def test_speculative_mode_on_a_dace_program_links_a_verified_pick_with_a_makefile(tmp_path: pathlib.Path) -> None:
    matrix = gcc_only(tmp_path).path
    out = tmp_path / "out"

    answer = mcpserver.run(Mode.SPECULATIVE, f"{REDUCTIONS}:scale", str(out), matrix=str(matrix))

    assert answer["picks"] and answer["best"] == str(out / "best")
    assert (out / "best" / "Makefile").is_file() and pathlib.Path(answer["report"]).is_file()


def test_a_program_that_names_no_dace_program_is_the_callers_error(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ToolError, match="not a @dace.program"):
        mcpserver.run(Mode.SPECULATIVE, f"{REDUCTIONS}:np", str(tmp_path / "out"))


def test_defaults_that_fail_the_check_are_a_tool_error_with_their_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Reproducer (never remove): ``DefaultsFailed`` left the server as an internal error."""

    def failed(*_: object, **__: object) -> object:
        raise api.DefaultsFailed("the default build of every scope disagrees with DaCe's default build")

    monkeypatch.setattr(api, "generate", failed)
    monkeypatch.setattr(mcpserver, "loaded", lambda program: None)

    with pytest.raises(ToolError, match="alloy_profile: the default build of every scope disagrees"):
        mcpserver.generated(Mode.PROFILE.value, "p.py:k", str(tmp_path), None, False, None, None, None)
