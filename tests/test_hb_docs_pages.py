# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The docs-md pages an agent reads hold text it can use: no Sphinx navigation, anchors, images or running page
headers it cannot use, an index whose line numbers land on their sections, and build_check parity with tool
(alloy-isa)."""

import re

import pytest
from hpcagent_agent.tools import build_check as build_check_tool
from hpcagent_agent.tools import registry
from hpcagent_bench import packets, plugins

from alloy.hb_plugin.pages import (
    ISA,
    LOST_LIGATURE,
    PLUGIN,
    SKILLS,
    Chapter,
    index_page_name,
    md_outline,
    norm,
    packets_block,
)
from alloy.hb_plugin.tools import alloy as alloy_tools


def test_the_tt_metal_docs_page_holds_no_raw_html() -> None:
    page = (SKILLS / "tt-metal-docs" / "SKILL.md").read_text()

    leftovers = re.findall(r"<(?:div|span|img|figure)\b[^>]*>", page)

    assert leftovers == [], leftovers[:5]


def test_the_docs_md_packets_of_plugin_toml_list_exactly_the_pages_on_disk() -> None:
    written = PLUGIN.read_text()

    assert packets_block() in written


def test_no_docs_md_page_holds_a_word_with_a_lost_pdf_ligature() -> None:
    # reproducer: the RVV page read "v�rst" and "�eld", so a grep for vfirst or field found nothing
    broken = {
        page.parent.name: len(LOST_LIGATURE.findall(page.read_text())) for page in SKILLS.glob("docs-md-*/SKILL.md")
    }

    assert not {name: n for name, n in broken.items() if n}, broken


# Reproducer: docs-md must expose the exact same build_check tool surface as tool (alloy-isa), while none does not
@pytest.mark.parametrize(
    ("docs_packet", "tool_packet", "language"),
    [
        ("docs-md-x86", "alloy-isa", "c"),
        ("docs-md-arm", "alloy-isa", "c"),
        ("docs-md-sm90", "alloy-isa", "cuda"),
        ("docs-md-gfx942", "alloy-isa", "hip"),
        ("docs-md-gfx90a", "alloy-isa", "hip"),
        ("docs-md-tensix", "alloy-isa-tensix", "c"),
        ("docs-md-softhier", "alloy-isa-softhier", "c"),
    ],
)
def test_docs_md_and_tool_have_identical_build_check_parity_while_none_does_not(
    docs_packet: str, tool_packet: str, language: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert build_check_tool.DESCRIPTION and alloy_tools.ISA  # register both tools in hpcagent_agent.tools.registry
    monkeypatch.setenv("HPCAGENT_BENCH_USER_PLUGIN_DIRS", str(PLUGIN.parent))
    plugins.register()

    none_resolved = packets.resolve("", language)
    docs_resolved = packets.resolve(docs_packet, language)
    tool_resolved = packets.resolve(tool_packet, language)

    assert none_resolved.tools == ()
    assert docs_resolved.tools == ("build_check",)
    assert tool_resolved.tools == ("alloy_isa", "build_check")
    assert set(tool_resolved.tools) - set(docs_resolved.tools) == {"alloy_isa"}
    assert set(docs_resolved.tools) - set(tool_resolved.tools) == set()

    # Check the live MCP tool surface under blind submission mode: identical build_check spec/prompt, absent in none.
    none_served = registry.served(
        registry.Setup.read({"AGENT_SUBMISSION_MODE": "blind", "HPCAGENT_BENCH_PACKET_TOOLS": ""})
    )
    docs_served = registry.served(
        registry.Setup.read(
            {"AGENT_SUBMISSION_MODE": "blind", "HPCAGENT_BENCH_PACKET_TOOLS": ",".join(docs_resolved.tools)}
        )
    )
    tool_served = registry.served(
        registry.Setup.read(
            {"AGENT_SUBMISSION_MODE": "blind", "HPCAGENT_BENCH_PACKET_TOOLS": ",".join(tool_resolved.tools)}
        )
    )

    assert "build_check" not in none_served and "alloy_isa" not in none_served
    assert "build_check" in docs_served and "alloy_isa" not in docs_served
    assert "build_check" in tool_served and "alloy_isa" in tool_served
    assert set(tool_served) - set(docs_served) == {"alloy_isa"}
    assert docs_served["build_check"].prompt == tool_served["build_check"].prompt
    assert docs_served["build_check"].description == tool_served["build_check"].description
    assert docs_served["build_check"].input_schema == tool_served["build_check"].input_schema


def packet_pages(packet: str) -> list[str]:
    plugins.register()
    return list(packets.resolve(f"docs-md-{packet}", "c").pages)


def page_lines(name: str) -> list[str]:
    return (SKILLS / name / "SKILL.md").read_text(encoding="utf-8").splitlines()


def index_entries(packet: str) -> dict[str, tuple[int, list[tuple[int, str]]]]:
    """Each page the index names: its line count and its ``(line, title)`` entries."""
    pages: dict[str, tuple[int, list[tuple[int, str]]]] = {}
    name = ""
    for line in page_lines(index_page_name(packet)):
        if m := re.match(r"^## (\S+) \((\d+) lines\)$", line):
            name = m.group(1)
            pages[name] = (int(m.group(2)), [])
        elif name and line.startswith(("- L", "    L")):
            pages[name][1].extend((int(n), title) for n, title in re.findall(r"L(\d+) (.+?)(?=[:;] L\d+ |;?$)", line))
    return pages


@pytest.mark.parametrize("packet", ["tensix", *ISA])
def test_a_docs_md_packet_opens_with_an_index_of_every_other_page(packet: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HPCAGENT_BENCH_USER_PLUGIN_DIRS", str(PLUGIN.parent))

    pages = packet_pages(packet)

    assert pages[0] == index_page_name(packet)
    assert list(index_entries(packet)) == pages[1:]
    assert len(page_lines(pages[0])) <= 600


# Reproducer: the index named pages `docs-md-softhier-01-all.md` with sections guessed from table captions
@pytest.mark.parametrize("packet", ["tensix", *ISA])
def test_every_index_line_number_lands_on_the_section_it_names(packet: str) -> None:
    pages = index_entries(packet)

    sizes = {name: (len(page_lines(name)), size) for name, (size, entries) in pages.items()}
    off = {
        (name, line, title)
        for name, (size, entries) in pages.items()
        for line, title in entries
        if norm(title) not in norm(page_lines(name)[line - 1])
    }
    assert {name: pair for name, pair in sizes.items() if pair[0] != pair[1]} == {}
    assert sum(len(entries) for size, entries in pages.values()) > len(pages)
    assert off == set()


def test_the_softhier_index_lists_the_rvv_numbered_sections_and_the_sdk_headers() -> None:
    titles = {title for size, found in index_entries("softhier").values() for line, title in found}

    assert "3.4. Vector type register, vtype" in titles
    assert "runtime/runtime/include/flex_runtime.h" in titles


# Reproducer: an inline ```code``` span toggled the fence state, so every ACLE chapter after State management fell into
# that one page, and the YAML comments "# LaTeX specific variables" became pages of their own
def test_a_markdown_source_splits_at_its_headings_outside_front_matter_and_fences_and_drops_front_matter() -> None:
    lines = ["---", "# LaTeX specific variables", "toc: true", "---", "# Preface", "text", "# Intro", "## Scope",
             'A ```"za"``` span', "```c", "# not a heading", "```", "# Neon", "## Types", "# Notices", "legal"]  # fmt: skip

    sut = md_outline(lines)

    assert sut == [Chapter("Intro", 6, 12, ((1, "Scope"),)), Chapter("Neon", 12, 14, ((1, "Types"),))]


#: The running page headers and footers each PDF repeated on every page.
RUNNING = re.compile(
    r"^\**(PTX ISA, Release|CUDA C\+\+ Programming Guide, Release|CUDA Math API Reference Manual, Release)"
    r'|^"AMD Instinct MI[23]00" Instruction Set Architecture$|^(Vol\. 2[A-D] \d+-\d+|\d+-\d+ Vol\. 2[A-D])$'
    r"|^INSTRUCTION SET REFERENCE, [A-Z]+(-[A-Z]+)?$|^[ivx\d]+ of \d+$"
)


# Reproducer: "INSTRUCTION SET REFERENCE, V" stood 714 times in the x86 V page, "PTX ISA, Release 9.4" 755 times
def test_no_docs_md_page_repeats_the_pdf_running_headers_and_footers() -> None:
    repeated = {
        page.parent.name: n
        for page in SKILLS.glob("docs-md-*/SKILL.md")
        if (n := sum(1 for line in page.read_text().splitlines() if RUNNING.match(line.strip())))
    }

    assert repeated == {}


# What each target's E3 kernels (GEMM, dual GEMM, FP16 flash attention, graupel's exp, pow and sqrt) look up
@pytest.mark.parametrize(
    ("packet", "words"),
    [
        ("x86", ("VFMADD231PS", "_mm512_fmadd_ps", "VCVTPH2PS", "VSQRTPS")),
        ("arm", ("vfmaq_f32", "svmla", "svmopa", "vcvt_f32_f16")),
        ("sm90", ("wgmma.mma_async", "mma.sync", "__hfma2", "__expf", "ex2.approx")),
        ("gfx942", ("V_MFMA_F32_32X32X8_F16", "__builtin_amdgcn_mfma", "V_EXP_F32")),
        ("gfx90a", ("V_MFMA_F32_32X32X", "V_EXP_F32", "V_SQRT_F32")),
        ("softhier", ("vfwmacc", "vfmacc", "vfsqrt", "flex_dma", "flex_global_barrier")),
        ("tensix", ("matmul_tiles", "exp_tile", "sqrt_tile", "cb_wait_front", "noc_async_read")),
    ],
)
def test_a_packet_holds_what_the_e3_kernels_of_its_target_need(
    packet: str, words: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HPCAGENT_BENCH_USER_PLUGIN_DIRS", str(PLUGIN.parent))
    text = "\n".join((SKILLS / page / "SKILL.md").read_text() for page in packet_pages(packet))

    assert [word for word in words if word not in text] == []


# Reproducer: "PCONFIG—Platform Configuration" opened its page as a header box and also ran in the footer, so dropping
# every recurring header text dropped the instruction's heading
def test_an_instruction_heading_atop_a_page_survives_while_its_running_footer_goes() -> None:
    lines = page_lines("docs-md-x86-04-chapter-4-instruction-set-reference-m-u")

    named = [line for line in lines if "PCONFIG\u2014Platform Configuration" in line]

    assert named == ["PCONFIG\u2014Platform Configuration"]
