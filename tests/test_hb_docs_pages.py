# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The docs-md pages an agent reads hold text it can use: no Sphinx navigation, anchors or images it cannot see."""

import re

from alloy.hb_plugin.pages import LOST_LIGATURE, PLUGIN, SKILLS, packets_block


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
